"""Produce one LLVM body library from the engine's device-dependent declarations."""

import errno
import gc
import hashlib
import io
import json
import os
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from functools import cached_property
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from taichi_forge_runtime.aot._archive import Archive, Budget
import zlib


def _bytes(value, *, sort_keys=False):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, sort_keys=sort_keys).encode()


def _signature_references(module_dir):
    index = module_dir.parent.parent / "bodies" / "signatures.index"
    if not index.is_file():
        return {}
    return {"signatures/" + path + ".json": path.rsplit("/", 1)[-1]
            for path in index.read_text(encoding="ascii").splitlines()}


def _link_inputs(directory, module, manifest):
    # These are the linker's actual inputs after native emission/restoration.
    # Unit offsets describe scratch storage; the archive uses digest order.
    native = {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in directory.rglob("*") if path.is_file()}
    native.update(_signature_references(directory))
    with (directory.parent.parent / "bodies" / "units.index").open(encoding="ascii") as index:
        units = [line.split()[0] for line in index]
    # Keep the complete, ordered contract in the archive reuse proof.
    entries = [(name, hashlib.sha256(_bytes(contract)).hexdigest())
               for name, contract in sorted(module._component_entries.items())]
    # A definition rename can change block membership without changing symbol order.
    from taichi_forge_runtime.aot._entry_catalog import REQUIREMENT
    from taichi_forge_runtime.aot._package_manifest import entry_headers

    headers = entry_headers(manifest)
    families = [REQUIREMENT, [(name, row["definition"], sorted(row.get("definitions", ())))
                              for name, row in sorted(headers.items())]]
    return hashlib.sha256(_bytes([sorted(native.items()), units, entries, families])).hexdigest()


def _reuse_archive(record, inputs, snapshot, destination):
    if not record or not inputs or not snapshot.is_file():
        return False
    receipt = [inputs, record.get("tcm_sha256"), record.get("entry_blocks")]
    if record.get("link") != hashlib.sha256(_bytes(receipt)).hexdigest():
        return False
    snapshot.replace(destination)
    return True


class _Projection:
    def __init__(self, directory, staging, *, cache_links=False, previous=None):
        self.directory = directory
        self.staging = staging
        self.cache_links = cache_links
        self.previous = previous
        self.link_inputs = None
        self.entry_imports = {}
        self.reused = False

    def finish(self, module, manifest, payloads):
        # All targets use the same LLVM emitter. Expose loose compiler outputs
        # to the single library transaction; there is no target archive here.
        directory = self.directory / "module"
        # Component roots can share a physical contract directory with entries.
        # Preserve their ordinary writer order for modules containing both.
        defer_entries = not module._component_roots
        module._save(directory, shared_component_contracts=True, defer_entries=defer_entries)
        absent_inputs = {}
        for symbol, entry in manifest["entries"].items():
            for index, spec in enumerate(entry["captures"], start=len(entry["arguments"])):
                for target in spec.get("absent_devices", ()):
                    absent_inputs.setdefault(target, {}).setdefault(symbol, []).append(index)
        if absent_inputs:
            (self.directory / "module" / "unified_absent_inputs.json").write_bytes(_bytes(absent_inputs, sort_keys=True))
        if defer_entries and self.cache_links:
            self.link_inputs = _link_inputs(directory, module, manifest)
            self.reused = _reuse_archive(self.previous, self.link_inputs, self.directory.parent / "baseline.tcm",
                                         self.staging / "code.tcm")
            if self.reused and self.previous["entry_blocks"]:
                _require_entry_blocks(manifest)
        for relative in sorted(payloads, key=Path):
            data = payloads[relative]
            path = self.staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            manifest["files"][relative] = hashlib.sha256(data).hexdigest()
        documents = (module._encode_component_entries(shared=True, imports=self.entry_imports)
                     if defer_entries and not self.reused else {})
        return manifest, documents


@contextmanager
def _preflight_gc():
    """Let young cycles retire while the private worker builds its live declaration graph."""
    thresholds = gc.get_threshold()
    if not gc.isenabled() or not thresholds[0] or not thresholds[2]:
        # Some interpreter versions do not schedule a separate oldest generation.
        yield
        return
    gc.set_threshold(thresholds[0], thresholds[1], 2**31 - 1)
    try:
        yield
    finally:
        gc.set_threshold(*thresholds)
        if gc.get_count()[2] >= thresholds[2]:
            # Pay the pending collection here, before timing or starting native emission.
            gc.collect()


def _worker(request, *, previous_declarations=None):
    import importlib
    import taichi_forge as ti
    from taichi_forge._lib import core
    from taichi_forge_build._build_log import build_log
    from ._package import PackageExportError, _export_package, _package_source_inputs, _preflight_package
    from ._package_export.compilation.build_cache import PackageBuildCache
    from ._package_export.compilation.compiler import PackageCompilation
    from ._package_export.sources.discovery import shader_assets

    if not Path(core.__file__).samefile(request["compiler"]):
        raise RuntimeError("Unified production worker loaded a different compiler")
    start = time.perf_counter()
    log = build_log("producer")
    if log:
        log.stage("initialize compiler and discover sources")
    directory = Path(request["directory"]) / "portable"
    directory.mkdir()
    options = request["options"].copy()
    named = options.pop("_named_exports", None)
    for name in ("default_fp", "default_ip"):
        if name in options:
            options[name] = getattr(ti, options[name])
    cache_dir = request["cache"]
    if cache_dir:
        options.update(offline_cache=True, offline_cache_file_path=str(Path(cache_dir) / "portable" / "native"))
    # The host Program owns frontend objects. Device predicates in numerical
    # definitions are emitted as IR and resolved by the prepare compiler.
    ti.init(arch=ti.cpu, enable_fallback=False, **options)
    producer_runtime = ti.lang.impl.get_runtime()
    roots = []
    discovery_roots = request["roots"] if request.get("distribution") else None
    if discovery_roots is not None:
        # Only this disposable producer needs the application on its import path.
        sys.path.insert(0, request["source_root"])
    tail_proof = []
    if request.get("import_prefix"):
        # Replay the cold application's imports, but only resolve and produce
        # the selected declarations below.
        _package_source_inputs((), ti.cpu, request["source_root"], build_cache=cache_dir,
                               discovery_roots=request["import_prefix"], tail_proof=tail_proof)
        added = [name for name, _ in request["roots"]]
        if tail_proof[-len(added):] != added:
            raise ValueError("Independent declarations executed outside the application tail")
    if discovery_roots is None:
        for name, filename in request["roots"]:
            module = importlib.import_module(name)
            if not Path(module.__file__).samefile(filename):
                raise ValueError(f"Unified export root changed origin: {name}")
            roots.append(module)
    source_root = request["source_root"]
    selection = request.get("numerical_slice")
    if selection is not None:
        from taichi_forge_build._numerical_slice import NumericalSlice

        selection = NumericalSlice(**selection)
    with _preflight_gc():
        replay = selection.replay if selection is not None else None
        if replay:
            from ._package_export.compilation import declaration_replay as _package_declaration_replay

            inputs = _package_declaration_replay.source_inputs(replay, roots, source_root, ti.cpu)
        else:
            inputs = _package_source_inputs(roots, ti.cpu, source_root, build_cache=cache_dir,
                                            discovery_roots=discovery_roots, tail_proof=tail_proof)
            roots = inputs[6]
        if selection is not None and selection.receiver_families:
            family_roots = selection.family_roots(inputs[4])
            if family_roots is not None:
                del inputs
                roots = family_roots
                inputs = _package_source_inputs(roots, ti.cpu, source_root, build_cache=cache_dir)
        if named is not None:
            from ._named_exports import project_inputs

            project_inputs(inputs, named)
        files, _, discovery, _, modules, _, packages, syntax = inputs
        contract = request.get("distribution")
        explicit = bool(contract) or (selection is not None and selection.explicit_publication)
        if contract:
            for alias, module in contract["exports"].items():
                if module not in modules:
                    raise PackageExportError(f"Unresolved public Host module {alias!r} -> {module!r}")
        assets = {} if replay else shader_assets(files, modules, syntax)
        cache = previous = retry_directory = None
        retry = False
        if cache_dir:
            if log:
                log.stage("load producer cache")
            cache = PackageBuildCache(Path(cache_dir) / "portable" / "declarations", files, modules,
                                      packages, (), "unified-bc-library", discovery=discovery, assets=assets,
                                      toolchain_files=request.get("toolchain_files"), previous=previous_declarations)
            unified = Path(cache_dir) / "unified"
            previous = _restore_leaf_cache(unified, directory.parent, cache)
            # Never mix a failed attempt with a published catalog or a selected relink.
            if (selection is None and cache.object_context and previous is None
                    and not (directory.parent / "bodies").exists()):
                retry_directory = unified
                retry = _restore_retry(unified, directory.parent, cache)
        if log:
            if selection is not None:
                mode = "incremental (selected definitions)"
            elif retry:
                mode = "retry (candidate captures, full declaration scope)"
            elif previous:
                mode = "incremental (previous build, full declaration scope)"
            elif (directory.parent / "bodies/roots.tcb").is_file():
                mode = "incremental (native catalog only)"
            else:
                mode = "cold"
            log.stage(f"{mode}: resolve declarations")
        host_queries = None
        if not replay and selection is not None and selection.host_query_builds and cache is not None:
            from taichi_forge_build._numerical_slice import HostDeclarationQueries

            host_queries = HostDeclarationQueries(selection.host_query_builds, selection.edited_helper, files,
                                                  (previous or {}).get("host_queries"))
        if replay:
            if log:
                log.write(f"reuse resolved declarations for {len(files)} source modules")
            declarations = _package_declaration_replay.declarations(inputs, cache, replay)
        else:
            declarations = _preflight_package(
                roots, inputs=inputs, build_cache=cache, portable=True, preflight_cache=cache_dir,
                template_calls=selection.template_calls if selection else None, host_queries=host_queries,
                selected_modules=(selection.modules if selection and selection.definitions
                                  and not selection.external_calls and not selection.template_calls else None))
        # The linker may only have imported a lazy public root. Use the
        # producer's actual discovery scope to prove ordinary method identity.
        if selection is not None:
            method_receivers = selection.method_receivers(modules)
        del inputs, files, modules
    # Import and declaration code may call a kernel and bake its result into a
    # different root. Device call edges cannot describe that Host dependency.
    preflight_without_kernels = (
        producer_runtime is ti.lang.impl.get_runtime() and producer_runtime.get_num_compiled_functions() == 0
    )
    preflight = time.perf_counter()
    with PackageCompilation(portable=True) as compilation, ExitStack() as files:
        if cache is not None and cache.object_context is not None:
            from ._package_export.compilation.helper_relink import HelperRelinker
            proofs = previous.get("value_proofs") if selection is not None and previous else None
            cache.relinker = HelperRelinker(directory.parent, cache.capture_syntax, files, value_proofs=proofs)
            if selection is None:
                cache.call_projections = {}
            bodies = directory.parent / "bodies"
            if (bodies / "baseline-path").is_file():
                cache.recover_root = _packed_root_recovery(bodies, files)
        # The incremental linker consumes this slice and publishes a complete
        # library. Its temporary archive never becomes a whole-library baseline.
        projection = _Projection(directory, Path(request["staging"]),
                                 cache_links=selection is None and cache is not None and cache.object_context is not None,
                                 previous=previous)
        from taichi_forge_build._indexed import CaptureSlots

        projection.capture_slots = CaptureSlots()
        retry_writer = None
        if retry_directory is not None:
            retry_writer = _retry_writer(retry_directory, directory.parent, cache, compilation, log)
        try:
            manifest, documents = _export_package(
                directory, declarations, source_root, (), "unified-bc-library", compilation,
                cache, assets, projection=projection, numerical_slice=selection, log=log, explicit_publication=explicit,
                retry_writer=retry_writer)
        except PackageExportError:
            if retry_writer:
                retry_writer(force=True)
            raise
        if log:
            log.stage("record producer results and retire compiler")
        root_imports = {}
        if cache is not None and cache.object_context is not None:
            counts = compilation.streaming_export_statistics()
            counts.update(preflight_seconds=preflight - start, compile_and_seal_seconds=time.perf_counter() - preflight)
            counts.update(projection.capture_slots.statistics())
            if tail_proof:
                counts["declaration_tail"] = tail_proof
            counts["unified_archive_reuses"] = int(projection.reused)
            counts["entry_projection_reuses"] = cache.entry_projection_hits
            counts["entry_projection_records"] = len(cache.entry_projections)
            counts["single_entry_reuses"] = cache.single_entry_hits
            singles = sum(len(family["visits"]) == 1 for family in cache.entry_families.values())
            counts["single_entry_records"] = singles
            counts["entry_family_reuses"] = cache.entry_family_hits
            counts["entry_family_records"] = len(cache.entry_families) - singles
            counts["helper_caller_relinks"] = cache.relinker.restores
            counts["helper_rejection_reuses"] = cache.relinker.rejections
            counts["inactive_rejection_reuses"] = cache.inactive_rejection_hits
            declarations = cache.declaration_record()
            if cache.resolved_sources:
                declarations["resolved_sources"] = cache.resolved_sources
            # A generated accessor or a non-replayable root can still own a
            # shared unit. Capture records already describe all other imports.
            roots = json.loads((directory / "module/unified_llvm.json").read_bytes())
            unobserved = {row["key"] for row in roots}
            for rows in cache.captures.values():
                unobserved.difference_update(rows)
            native_imports = set()
            for symbol in unobserved:
                record = compilation.module._aot_builder._build_object_key(symbol, None)
                if not record:
                    break
                native = json.loads(record)
                native_imports.update(native["imports"])
                root_imports[native["unit"]] = native["imports"]
            else:
                declarations["uncaptured_imports"] = sorted(native_imports)
            from taichi_forge_build._declaration_history import write_declarations

            with (directory.parent / "portable-declarations.json").open("wb") as stream:
                write_declarations(stream, declarations)
    # Link the encoded documents directly after retiring the compiler. Passing
    # them through individual scratch files would require a second lookup and
    # read per entry even for a two-root incremental rebuild.
    value_routes = {}
    exclusions = set()
    if cache is not None and cache.object_context is not None:
        from taichi_forge_build._value_functions import value_function_index, value_types
        from taichi_forge_build._unified_relink import load_dependency_rows, write_dependency_rows

        # The incremental linker merges its own selected rows with the baseline.
        dependency_rows = {} if selection is None else None
        prior_rows = load_dependency_rows(Path(cache_dir) / "unified", previous) if selection is None else None
        # A retry can also contain restored captures with no live projection.
        # Their short-lived JSON trees have no cycles. Avoid repeatedly scanning
        # the engine during this private worker phase, including on recovery.
        automatic = gc.isenabled()
        gc.disable()
        try:
            value_routes = value_function_index(declarations, manifest, exclusions,
                                                dependency_rows=dependency_rows, prior_rows=prior_rows,
                                                root_imports=root_imports, projections=cache.call_projections)
        finally:
            cache.call_projections = None
            if automatic:
                gc.enable()
        if dependency_rows is not None:
            rows_digest = write_dependency_rows(directory.parent, dependency_rows)
        del prior_rows, dependency_rows
    retained = None
    budget = Budget()
    if projection.reused:
        destination = projection.staging / "code.tcm"
        with Archive(destination, budget=budget) as archive:
            stored = json.loads(archive.read("value_routes.json")) if "value_routes.json" in archive.namelist() else {}
            selected = (json.loads(archive.read("value_implementations.json")) if stored else {})
            from taichi_forge_runtime.aot._native_records import read_imports

            index = json.loads(archive.read("unified_llvm.json"))
            entries = index["entries"]
            published = read_imports(archive, entries)
            from taichi_forge_runtime.aot._native_records import read_entry_imports

            projection.entry_imports = read_entry_imports(archive, index)
            requested = {key: tuple(sorted(set(root_imports[key]))) for key in set(entries.values()) if key in root_imports}
            if stored != value_routes or selected or published != requested:
                # Only routes or imports changed. Retain the proved catalog
                # alongside the contract blocks already covered by the receipt.
                from taichi_forge_runtime.aot._entry_catalog import CATALOG

                retained = [(name, path.removeprefix("records/")) for name, path in index["members"].items()]
                if "entry_catalog_sha256" in index:
                    retained.append((CATALOG, archive.read(CATALOG)))
        if retained is not None:
            destination.replace(directory.parent / "baseline.tcm")
            projection.reused = False
    if not projection.reused:
        if log:
            log.stage("link and write code.tcm")
        snapshot = directory.parent / "baseline.tcm"
        prior = Archive(snapshot, budget=budget) if snapshot.is_file() else nullcontext(None)
        with prior as source, zipfile.ZipFile(projection.staging / "code.tcm", "w") as archive:
            baseline = _CompressedMembers(source)
            module = directory / "module"
            rows = json.loads((module / "unified_llvm.json").read_bytes())
            roots = {row["key"]: row["value"] for row in rows}
            if len(roots) != len(rows) or (not roots and (selection is None or manifest["entries"])):
                raise ValueError("Invalid unified LLVM entry table")
            records = retained if retained is not None else _module_members(module, manifest, documents, roots)
            _write_library(archive, baseline, roots, records,
                           directory.parent / "bodies", manifest, value_routes=value_routes, root_imports=root_imports,
                           entry_imports=projection.entry_imports)
    elif log:
        log.write("reused complete code.tcm")
    if log:
        log.stage("write manifest and producer statistics")
    if cache is not None and cache.object_context is not None:
        from taichi_forge_runtime.aot._entry_catalog import REQUIREMENT
        statistics = dict(
            version=3, context=cache.object_context, native_context=cache.native_context,
            produce=counts, link_inputs=projection.link_inputs, preflight_without_kernels=preflight_without_kernels,
            entry_blocks=REQUIREMENT in manifest.get("runtime_requirements", ()))
        statistics["value_types"] = value_types(value_routes)
        if replay:
            counts["reused_declaration_modules"] = list(replay["sources"])
        if selection is None:
            statistics["dependency_rows"] = rows_digest
        else:
            statistics["value_exclusions"] = sorted(exclusions)
            statistics["method_receivers"] = method_receivers
        if host_queries is not None:
            statistics["host_queries"] = host_queries.record
        (directory.parent / "portable-statistics.json").write_bytes(_bytes(statistics))
    from taichi_forge_build._indexed import write_production_index

    # Full exports and private relink inputs share one representation.
    del manifest["frontend_target"]
    write_production_index(projection.staging, manifest, request["targets"], request["capabilities"],
                           distribution=request.get("distribution"), partial=selection is not None)
    if log:
        log.finish()


def _run_worker(request_path):
    from ._package import PackageExportError
    from taichi_forge_build._numerical_slice import SliceUnavailable

    try:
        _worker(json.loads(request_path.read_bytes()))
    except SliceUnavailable as error:
        (request_path.parent / "slice-unavailable.txt").write_text(str(error), encoding="utf8")
        raise SystemExit(3) from None
    except PackageExportError as error:
        (request_path.parent / "export-error.txt").write_text(str(error), encoding="utf8")
        raise SystemExit(1) from None


_COMPRESSION_LEVEL = 6


def _write_member(archive, name, data):
    info = zipfile.ZipInfo(name, date_time=(2000, 12, 1, 0, 0, 0))
    archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=_COMPRESSION_LEVEL)


def _write_table(archive, name, data):
    """Keep distant changes in large symbol tables independently transferable.

    The sorted tables share digest keys but have different row formats. Use
    the low bits of those keys as stable boundaries, even after insertion or
    removal. Resetting the deflate window does not alter the logical member.
    """
    from taichi_forge_build._indexed import deflate_table

    if len(data) < 32 * 1024 or len(data) >= zipfile.ZIP64_LIMIT // 2:
        _write_member(archive, name, data)
        return
    chunks = deflate_table(data, _COMPRESSION_LEVEL, raw=True)

    # As in _CompressedMembers, zipfile still owns the central directory.
    # The record is small enough for a normal local header even in ZIP64.
    info = zipfile.ZipInfo(name, date_time=(2000, 12, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    info.CRC = zlib.crc32(data)
    info.file_size = len(data)
    info.compress_size = sum(map(len, chunks))
    info.header_offset = archive.start_dir
    archive.fp.seek(archive.start_dir)
    archive.fp.write(info.FileHeader())
    archive.fp.writelines(chunks)
    archive.start_dir = archive.fp.tell()
    archive.filelist.append(info)
    archive.NameToInfo[name] = info


def _module_members(module, manifest, documents, roots):
    from taichi_forge_runtime.aot._entry_catalog import entry_name, pack_entries
    from taichi_forge_runtime.aot._package_manifest import entry_headers

    paths = {path.relative_to(module).as_posix(): path for path in module.rglob("*") if path.is_file()}

    def read(name):
        if name in documents:
            return documents.pop(name)
        return paths.pop(name).read_bytes()

    headers = {symbol: row for symbol, row in entry_headers(manifest).items()
               if entry_name(symbol) in documents or entry_name(symbol) in paths}
    if headers:
        yield from pack_entries(headers, roots, read)
    references = _signature_references(module)
    for name in sorted(paths.keys() | documents.keys() | references.keys()):
        if name != "unified_llvm.json":
            yield name, references[name] if name in references else read(name)


def _require_entry_blocks(manifest):
    from taichi_forge_runtime.aot._entry_catalog import REQUIREMENT

    manifest["runtime_requirements"] = sorted(set(manifest.get("runtime_requirements", ())) | {REQUIREMENT})


def _selected_units(archive):
    """Physical value records can satisfy exact imports of the same digest."""
    if "value_implementations.json" not in archive.NameToInfo:
        return {}
    table = json.loads(archive.read("value_implementations.json"))
    if not isinstance(table, dict) or any(not isinstance(row, dict) for row in table.values()):
        raise ValueError("Invalid unified value implementations")
    result = {}
    for variants in table.values():
        for digest in variants.values():
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("Invalid unified value digest")
            name = "value_functions/" + digest + ".bc"
            if name in archive.NameToInfo:
                result[digest] = name
    return result


class _CompressedMembers:
    """Transfer local ZIP records from a verified Forge archive, in new link order."""

    def __init__(self, baseline):
        from taichi_forge_runtime.aot._native_records import record_spans

        self.source = baseline
        self.spans = record_spans(baseline) if baseline is not None else {}

    @cached_property
    def packed_units(self):
        from ._unified_unit_blocks import index_blocks

        if not any(name.startswith("unit_blocks/") for name in self.spans):
            return {}
        return index_blocks(self.source, json.loads(self.source.read("unified_llvm.json")))

    @cached_property
    def selected_units(self):
        return _selected_units(self.source) if self.source is not None else {}

    def unit_member(self, digest):
        name = "code_units/" + digest + ".bc"
        return name if name in self.spans else self.selected_units.get(digest, name)

    def read_unit(self, digest):
        from ._unified_unit_blocks import block_name, unpack_units

        if digest not in self.packed_units:
            return self.source.read(self.unit_member(digest))
        group, _ = self.packed_units[digest]
        # A partial relink can split or merge an old group. Retain just the
        # last decoded block; unchanged groups transfer their compressed bytes.
        if group != getattr(self, "_decoded_group", None):
            self._decoded = unpack_units(group, self.source.read(block_name(group)))
            self._decoded_group = group
        return self._decoded[digest]

    def copy_to(self, target, name):
        member = self.spans.get(name)
        if member is None:
            return False
        self._copy_run(target, [member])
        return True

    def copy_retained(self, target, names):
        """Copy contiguous retained records together, keeping the requested order."""
        run = []
        end = None
        for name in names:
            info, size = self.spans[name]
            if run and info.header_offset != end:
                self._copy_run(target, run)
                run = []
            run.append((info, size))
            end = info.header_offset + size
        if run:
            self._copy_run(target, run)

    def _copy_run(self, target, run):
        first = run[0][0].header_offset
        last, size = run[-1]
        remaining = last.header_offset + size - first
        self.source.fp.seek(first)
        target.fp.seek(target.start_dir)
        while remaining:
            chunk = self.source.fp.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise EOFError(f"Incomplete cached ZIP member {last.filename}")
            target.fp.write(chunk)
            remaining -= len(chunk)
        # zipfile owns the central directory and ZIP64 bookkeeping. Only
        # local records are invariant under relocation.
        for info, _ in run:
            moved = copy(info)
            moved.header_offset = target.start_dir + info.header_offset - first
            target.filelist.append(moved)
            target.NameToInfo[info.filename] = moved
        target.start_dir = target.fp.tell()


def _write_library(archive, baseline, roots, records, directory, manifest, *, value_bindings=(),
                   value_routes=None, implementations=None, fresh_values=None,
                   root_imports=None, entry_imports=None):
    """Link logical records and numerical units in the same order for full and partial builds."""
    from taichi_forge_runtime.aot._entry_catalog import CATALOG

    members = {}
    catalog = None
    written = set()
    for relative, data in records:
        if relative == CATALOG:
            catalog = data
            continue
        existing = isinstance(data, str)
        digest = data if existing else hashlib.sha256(data).hexdigest()
        physical = "records/" + digest
        members[relative] = physical
        if physical not in written:
            if not baseline.copy_to(archive, physical):
                if existing:
                    raise ValueError(f"Missing referenced unified LLVM record: {digest}")
                writer = _write_table if relative in ("__content__", "unified_abi.json") else _write_member
                writer(archive, physical, data)
            written.add(physical)
    blocks = _write_units(archive, directory, baseline, roots, manifest)
    # A partial link can append a new root in a different order than a
    # clean build. Use the same ordinals as the source and import tables.
    index = dict(version=3 if blocks else 2, entries=dict(sorted(roots.items())), members=members)
    if catalog is not None:
        _require_entry_blocks(manifest)
        index["entry_catalog_sha256"] = hashlib.sha256(catalog).hexdigest()
        _write_member(archive, CATALOG, catalog)
    if blocks:
        index["unit_blocks"] = blocks
    if value_bindings:
        index.update(version=4, unit_blocks=blocks, value_bindings=value_bindings)
        for digest in sorted({row[1] for group in value_bindings.values() for row in group}):
            member = f"value_functions/{digest}.bc"
            if not baseline.copy_to(archive, member):
                raise ValueError("Missing bound value function " + digest)
    if value_routes:
        if value_bindings:
            raise ValueError("Cannot mix legacy and fixed unified helper bindings")
        index.update(version=5, unit_blocks=blocks)
        _write_member(archive, "value_routes.json", _bytes(value_routes, sort_keys=True))
    if root_imports:
        from taichi_forge_runtime.aot._native_records import pack_imports

        _write_table(archive, "unit_imports.json", _bytes(pack_imports(roots, root_imports)))
    _write_table(archive, "unified_llvm.json", _bytes(index))
    if value_routes:
        from taichi_forge_build._value_functions import write_implementations
        write_implementations(archive, baseline, implementations or {}, fresh_values or {})
    if entry_imports:
        _write_entry_imports(archive, roots, members, entry_imports)


def _write_entry_imports(archive, roots, members, imports):
    from taichi_forge_runtime.aot._native_records import pack_entry_imports

    _write_member(archive, "entry_imports.json", _bytes(pack_entry_imports(roots, members, imports)))


def _write_units(archive, directory, baseline, roots, manifest):
    from taichi_forge_runtime.aot._package_manifest import entry_headers
    from ._unified_unit_blocks import block_candidates, block_name, deflate_size, stripe_units, verify_unit

    offsets, sizes = {}, {}
    with (directory / "units.index").open(encoding="ascii") as index:
        for row in index:
            digest, *span = row.split()
            if span != ["baseline"]:
                offsets[digest], sizes[digest] = map(int, span)
            elif digest in baseline.packed_units:
                sizes[digest] = baseline.packed_units[digest][1]
            else:
                member = baseline.spans.get(baseline.unit_member(digest))
                if member is None:
                    raise ValueError(f"Missing referenced unified LLVM unit: {digest}")
                sizes[digest] = member[0].file_size

    packed = set()
    groups = []
    with (directory / "units.bin").open("rb") as stream:
        def read(digest):
            if digest in offsets:
                stream.seek(offsets[digest])
                data = stream.read(sizes[digest])
            else:
                data = baseline.read_unit(digest)
            return verify_unit(digest, data)

        # Grouping needs only the definition name. Opening retained contracts
        # here would also force the manifest writer to encode them again.
        for group in block_candidates(entry_headers(manifest), roots, sizes):
            name = block_name(group)
            first = group[0][0]
            if first in baseline.packed_units and baseline.packed_units[first][0] == group:
                baseline.copy_to(archive, name)
            else:
                units = [read(digest) for digest, _ in group]
                # Charge the full (uncompressed) extra index rows. Compare
                # actual compressed data and keep the winning ZIP record.
                separate = 0
                for (digest, _), unit in zip(group, units):
                    cached = baseline.spans.get("code_units/" + digest + ".bc")
                    separate += cached[0].compress_size if cached else deflate_size(unit, _COMPRESSION_LEVEL)
                with zipfile.ZipFile(io.BytesIO(), "w") as trial:
                    _write_member(trial, name, stripe_units(units))
                    if trial.getinfo(name).compress_size + len(_bytes(group)) >= separate:
                        continue
                    _CompressedMembers(trial).copy_to(archive, name)
            groups.append(group)
            packed.update(digest for digest, _ in group)

        for digest in sorted(sizes.keys() - packed):
            name = "code_units/" + digest + ".bc"
            if not baseline.copy_to(archive, name):
                _write_member(archive, name, read(digest))
    return groups


def _init_options():
    from taichi_forge._lib import core
    from taichi_forge.lang import impl

    runtime = impl.get_runtime()
    if runtime.prog is None:
        return {}
    cfg = impl.current_cfg()
    options = {name: getattr(cfg, name) for name, source in core._get_compile_option_sources(cfg).items()
               if source in ("init_keyword", "direct_assignment")}
    for name in ("fast_math", "debug", "default_fp", "default_ip"):
        value = getattr(cfg, name)
        options[name] = str(value) if name.startswith("default_") else value
    options["short_circuit_operators"] = runtime.short_circuit_operators
    return options


def _pin_baseline(archive, expected, workspace):
    if not isinstance(expected, str):
        return False
    snapshot = workspace / "baseline.tcm"
    try:
        digest = hashlib.sha256()
        with archive.open("rb") as source, snapshot.open("wb") as target:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
                target.write(chunk)
        if digest.hexdigest() == expected:
            with Archive(snapshot) as previous:
                members = [name for name in previous.namelist() if name.startswith(("code_units/", "records/"))]
                # A restored caller may import a selected body directly while
                # an older caller still redirects to it. Never alias an old
                # slot to a different digest. The writer verifies the bytes.
                members.extend("code_units/" + key + ".bc" for key in _selected_units(previous))
                if any(name.startswith("unit_blocks/") for name in previous.namelist()):
                    from ._unified_unit_blocks import index_blocks
                    packed = index_blocks(previous, json.loads(previous.read("unified_llvm.json")))
                    members.extend("code_units/" + digest + ".bc" for digest in packed)
            (workspace / "bodies" / "baseline-members.index").write_text("\n".join(members), encoding="ascii")
            return True
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile):
        pass
    (workspace / "bodies" / "baseline-members.index").unlink(missing_ok=True)
    snapshot.unlink(missing_ok=True)
    return False


def _packed_root_recovery(bodies, files):
    """Offer a verified root to the native closure check when the whole archive no longer matches."""
    from ._unified_unit_blocks import block_name, index_blocks, unpack_units, verify_unit

    unreadable = (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error)
    # This archive can locate bytes only. Never borrow its slots, compressed
    # records or membership proofs. Helpers still have individual members.
    try:
        path = os.fsdecode((bodies / "baseline-path").read_bytes())
        archive = files.enter_context(Archive(path))
        groups = json.loads(archive.read("unified_llvm.json"))["unit_blocks"]
        packed = {}
        for group in groups:
            try:
                packed.update(index_blocks(archive, {"unit_blocks": [group]}))
            except unreadable:
                continue  # A missing block need not invalidate its neighbours.
    except unreadable:
        return None
    if not packed:
        return None

    def recover(native):
        try:
            digest = json.loads(native)["unit"]
            if digest in packed:
                group, _ = packed.pop(digest)
                lanes = unpack_units(group, archive.read(block_name(group)))
                data = verify_unit(digest, lanes[digest])
                target = bodies / "relinked"
                target.mkdir(exist_ok=True)
                (target / digest).write_bytes(data)
        except unreadable:
            pass  # An unreadable lane is an ordinary cache miss.

    return recover


def _retry_writer(directory, workspace, cache, compilation, log, *, interval=300):
    """Bound lost work on a cold worker exit without publishing a partial build."""
    deadline = time.monotonic() + interval
    previous = cache.previous.get("captures", {})
    retained = 0
    if isinstance(previous, dict):
        retained = sum(len(rows) for rows in previous.values() if isinstance(rows, dict))

    def save(*, force=False):
        nonlocal deadline, retained
        if not cache.captures or (not force and time.monotonic() < deadline):
            return
        # Recovery also walks the full declaration set. Avoid replacing a
        # later checkpoint with an earlier prefix on a second interruption.
        # An explicit export error still records the current failing frontier.
        count = sum(map(len, cache.captures.values()))
        if not force and count <= retained:
            deadline = time.monotonic() + min(interval, 10)
            return
        started = time.monotonic()
        try:
            _save_retry(directory, workspace, cache, compilation.module._aot_builder)
            retained = count
            if log:
                log.write(f"saved retry captures in {time.monotonic() - started:.3f}s")
        except Exception as error:
            # A cache failure must not abort a build or mask its diagnostic.
            if log:
                log.write(f"could not retain optional retry captures: {error}")
        finally:
            # As the snapshot grows, keep its cost small relative to production.
            now = time.monotonic()
            deadline = now + max(interval, 20 * (now - started))

    return save


def _save_retry(directory, workspace, cache, builder):
    """Keep completed capture candidates without promoting any module, host file or entry family."""
    with tempfile.TemporaryDirectory(dir=workspace) as temp:
        scratch = Path(temp)
        builder.dump(str(scratch), "")
        _write_retry(directory, workspace, cache, scratch)


def _write_retry_captures(archive, records):
    from taichi_forge_build._declaration_history import write_declarations

    info = zipfile.ZipInfo("captures.json", date_time=(2000, 12, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    with archive.open(info, "w") as stream:
        write_declarations(stream, records)


def _write_retry(directory, workspace, cache, scratch):
    from taichi_forge_build._digests import file_digest

    bodies = workspace / "bodies"
    snapshot = workspace / "baseline.tcm"
    prior = Archive(snapshot) if snapshot.is_file() else nullcontext(None)
    path = workspace / "retry.zip"
    with prior as source, zipfile.ZipFile(path, "w") as archive:
        baseline = _CompressedMembers(source)
        # No sealed entry table yet. Store individual units and signatures in
        # the ordinary link format, including references from an earlier retry.
        _write_units(archive, bodies, baseline, {}, {})
        for signature in sorted((scratch / "signatures").rglob("*.json")):
            _write_member(archive, "records/" + signature.stem, signature.read_bytes())
        index = bodies / "signatures.index"
        if index.exists():
            for entry in index.read_text(encoding="ascii").split():
                if not baseline.copy_to(archive, "records/" + entry.rsplit("/", 1)[-1]):
                    return
        _write_retry_captures(archive, dict(
            captures=cache.captures, layouts=cache.layout_records, call_offsets=cache.call_offsets))
    receipt = workspace / "retry.json"
    receipt.write_bytes(_bytes(dict(version=1, context=cache.object_context, digest=file_digest(path))))
    directory.mkdir(parents=True, exist_ok=True)
    _publish_cache_file(path, directory / "retry.zip")
    _publish_cache_file(receipt, directory / "retry.json")


def _restore_retry(directory, workspace, cache):
    """Reuse only through restore_capture, which rechecks sources, bindings and layout."""
    try:
        record = json.loads((directory / "retry.json").read_bytes())
        if record["version"] != 1 or record["context"] != cache.object_context:
            return False
        (workspace / "bodies").mkdir(exist_ok=True)
        if not _pin_baseline(directory / "retry.zip", record["digest"], workspace):
            return False
        with Archive(workspace / "baseline.tcm") as archive:
            data = json.loads(archive.read("captures.json"))
        cache.previous = {key: data[key] for key in ("captures", "layouts", "call_offsets")}
        return True
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile):
        return False


def _restore_leaf_cache(directory, workspace, cache):
    if cache.object_context is None:
        return
    try:
        record = json.loads((directory / "latest.json").read_bytes())
        if not isinstance(record, dict) or record.get("version") != 3:
            return
        same_producer = record.get("context") == cache.object_context
        if not same_producer and record.get("native_context") != cache.native_context:
            return
        archive = Path(record["output"]) / "code.tcm"
        if not zipfile.is_zipfile(archive):
            return
        bodies = workspace / "bodies"
        bodies.mkdir()
        for field, filename in (("catalog", "roots.tcb"), ("helpers", "helpers.tcb"), ("calls", "calls.tcb")):
            digest = record.get(field)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                continue
            try:
                catalog = (directory / (digest + ".tcb")).read_bytes()
            except OSError:
                continue
            if hashlib.sha256(catalog).hexdigest() == digest:
                (bodies / filename).write_bytes(catalog)
        if not _pin_baseline(archive, record.get("tcm_sha256"), workspace):
            (bodies / "baseline-path").write_bytes(os.fsencode(archive))
        # A change to the frontend or linker still requires a fresh archive.
        return record if same_producer else None
    except (OSError, ValueError, TypeError, KeyError):
        return


def _publish_cache_file(source, target):
    # Most local builds can commit a completed file with a single rename.
    # A cache on another volume still requires a private copy before replace.
    try:
        os.replace(source, target)
    except OSError as error:
        if error.errno != errno.EXDEV and getattr(error, "winerror", None) != 17:
            raise
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                with source.open("rb") as reader:
                    shutil.copyfileobj(reader, stream)
                stream.close()
                os.replace(temp, target)
            finally:
                stream.close()
                temp.unlink(missing_ok=True)


def _publish_declarations(source, target):
    # A target-only switch can reuse every declaration. Keep the existing
    # inode and its hard-linked frozen pins only after exact byte comparison.
    try:
        if source.stat().st_size == target.stat().st_size:
            with source.open("rb") as new, target.open("rb") as old:
                while True:
                    block = new.read(1 << 20)
                    if block != old.read(1 << 20):
                        break
                    if not block:
                        return
    except OSError:
        pass
    _publish_cache_file(source, target)


def _record_leaf_cache(cache_dir, workspace, output, archive_digest):
    directory = Path(cache_dir) / "unified"
    receipt = workspace / "portable-statistics.json"
    if not receipt.is_file():
        return
    try:
        record = json.loads(receipt.read_bytes())
        record["output"] = str(output)
        inputs = record.pop("link_inputs", None)
        # Slices cannot replace an entire library. They can still supply its
        # packed units to the next producer through the indexed snapshot.
        record["tcm_sha256"] = archive_digest
        if inputs is not None:
            record["link"] = hashlib.sha256(_bytes([inputs, archive_digest, record["entry_blocks"]])).hexdigest()
        directory.mkdir(parents=True, exist_ok=True)
        for field, filename in (("catalog", "roots.tcb"), ("helpers", "helpers.tcb"), ("calls", "calls.tcb")):
            source = workspace / "bodies" / filename
            if field == "calls" and not source.is_file():
                continue
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            # The catalogs are immutable and readers may still have them open
            # on Windows. Only install a missing or damaged content object.
            target = directory / (digest + ".tcb")
            try:
                present = hashlib.sha256(target.read_bytes()).hexdigest() == digest
            except FileNotFoundError:
                present = False
            if not present:
                _publish_cache_file(source, target)
            record[field] = digest
        declarations = directory.parent / "portable" / "declarations"
        declarations.mkdir(parents=True, exist_ok=True)
        _publish_declarations(workspace / "portable-declarations.json", declarations / "latest.json")
        if record.get("dependency_rows"):
            _publish_cache_file(workspace / "dependency-rows.json", directory / "dependency-rows.json")
        receipt.write_bytes(_bytes(record))
        _publish_cache_file(receipt, directory / "latest.json")
        # The published catalog supersedes the optional cold retry copy.
        if (directory / "retry.json").exists():
            try:
                (directory / "retry.json").unlink(missing_ok=True)
                (directory / "retry.zip").unlink(missing_ok=True)
            except OSError:
                pass
    except OSError as error:
        warnings.warn(f"Unified package published; optional producer cache update failed: {error}",
                      RuntimeWarning, stacklevel=2)


def export_library(package, output, arch, caps, source_root, build_cache, *, numerical_slice=None, options=None,
                   files_only=False, distribution=None):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_build._build_log import build_log
    from ._package_export.sources.discovery import application_root_files, package_roots

    log = build_log("request")
    if log:
        log.stage("resolve export inputs")
    if arch is None:
        arch = ("x64", "cuda", "vulkan")
    elif not isinstance(arch, (tuple, list)):
        arch = (arch,)
    names = [getattr(value, "name", value) for value in arch]
    targets = list(dict.fromkeys("x64" if name == "cpu" else name for name in names))
    if not targets or set(targets) - {"x64", "cuda", "vulkan"}:
        raise ValueError("Unified LLVM targets must be x64, cuda or vulkan")
    capability_sets = caps if isinstance(caps, dict) else {name: list(caps or ()) for name in targets}
    if distribution is not None:
        from taichi_forge_runtime.aot._distribution import public_contract

        # The common case publishes modules under their own Python names.
        # Only renamed imports need an explicit mapping.
        if isinstance(distribution, dict) and isinstance(distribution.get("exports"), (list, tuple)):
            exports = distribution["exports"]
            if not all(isinstance(name, str) for name in exports):
                raise ValueError("Expected public Host module names")
            distribution = dict(distribution, exports={name: name for name in exports})
        distribution = dict(public_contract(distribution), visibility="explicit")
        root_files = application_root_files(package, source_root)
    else:
        roots = package_roots(package, source_root)
        root_files = [(root.__name__, str(Path(root.__file__).resolve())) for root in roots]
    options = _init_options() if options is None else options
    if log:
        log.write(f"export {', '.join(name for name, _ in root_files)} for {', '.join(targets)}")
    frozen = build_cache if isinstance(build_cache, FrozenBuildCache) else None
    # Only the complete public request owns a receipt. A relink invokes
    # export_library again with a private numerical slice and its own catalog.
    if frozen is None and numerical_slice is None and source_root and build_cache is not None:
        frozen = FrozenBuildCache._for_source_export(build_cache, source_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    if frozen is not None:
        if not source_root or frozen.kernel_root != Path(source_root).resolve():
            raise ValueError("The frozen numerical source root must match the export source root")
        # One recipe can request different roots, targets or compiler settings.
        build_cache = frozen.producer_cache
        restored = frozen.restore_unified_export(output, root_files, targets, capability_sets, options,
                                                 files_only=files_only, indexed=True, distribution=distribution)
        if restored is not None:
            if log:
                log.finish()
            return restored
        if log and frozen.last:
            log.write("no matching receipt or isolated edit; resolving the full declaration scope")
    return _produce(output, root_files, targets, capability_sets, options, source_root, build_cache, numerical_slice,
                    frozen=frozen, log=log, run_worker=_spawn_worker, distribution=distribution)


def _spawn_worker(request):
    from ._package import PackageExportError

    workspace = Path(request["directory"])
    request_path = workspace / "request.json"
    env = os.environ.copy()
    if "toolchain_files" in request:
        prefix = request.pop("tool_bytecode", str(workspace / "bytecode"))
        env.update(PYTHONPYCACHEPREFIX=prefix, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(str(Path(path or ".").resolve()) for path in sys.path)
    # A Program owns the frontend's field trees, kernel factories and target
    # selection. Isolate those lifetimes from the caller and from one another.
    worker = ("import sys; from pathlib import Path; "
              "from taichi_forge.aot._unified_package import _run_worker; "
              "_run_worker(Path(sys.argv[1]))")
    request_path.write_bytes(_bytes(request))
    result = subprocess.run([sys.executable, "-c", worker, str(request_path)], env=env)
    if result.returncode:
        if "numerical_slice" in request and result.returncode == 3:
            from taichi_forge_build._numerical_slice import SliceUnavailable
            reason = workspace / "slice-unavailable.txt"
            if reason.is_file():
                raise SliceUnavailable(reason.read_text(encoding="utf8"))
        error_path = workspace / "export-error.txt"
        if error_path.is_file():
            raise PackageExportError(error_path.read_text(encoding="utf8"))
        result.check_returncode()


def _produce(output, root_files, targets, capability_sets, options, source_root, build_cache, numerical_slice,
             *, frozen=None, log=None, run_worker, distribution=None):
    from taichi_forge._lib import core
    from ._package import _publish_package

    with tempfile.TemporaryDirectory(prefix=".forge-unified-build-", dir=output.parent) as temporary:
        workspace = Path(temporary)
        request = dict(directory=str(workspace), compiler=core.__file__, options=options,
                       roots=root_files, targets=targets, capabilities=capability_sets, distribution=distribution,
                       source_root=str(Path(source_root).resolve()) if source_root else None,
                       cache=str(Path(build_cache).resolve()) if build_cache is not None else None)
        if frozen is not None:
            from taichi_forge_build._toolchain import source_records

            request["toolchain_files"] = source_records(frozen.memo)
        if numerical_slice is not None:
            request["numerical_slice"] = numerical_slice
        staging = Path(tempfile.mkdtemp(prefix=".forge-package-", dir=output.parent))
        complete = False
        try:
            request["staging"] = str(staging)
            if log:
                log.stage("run producer worker")
            if frozen is not None and frozen.key is not None:
                with frozen.preparing_tool_bytecode(workspace) as prefix:
                    run_worker(dict(request, tool_bytecode=prefix))
            else:
                run_worker(request)
            if log:
                log.stage("publish package and cache")
            document = json.loads((staging / "package.json").read_bytes())
            digest = document["tcm_sha256"]
            complete = True
            _publish_package(staging, output)
            if build_cache is not None:
                _record_leaf_cache(build_cache, workspace, output, digest)
            if frozen is not None:
                frozen._record(output, inputs_verified=False, tcm_digest=digest)
        finally:
            if not complete:
                shutil.rmtree(staging)
    if log:
        log.finish()
    return document
