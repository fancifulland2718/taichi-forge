"""Physical records of a native archive, shared by the linker and delivery."""

import re


BLOCK_LIMIT = 512 * 1024
DEVICE_BLOCKS = "device_unit_blocks.json"
_DIGEST = re.compile("[0-9a-f]{64}")


def _is_digest(value):
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def block_name(group):
    return "unit_blocks/" + group[0][0] + ".bin"


def index_blocks(archive, index):
    locations = {}
    for rows in index["unit_blocks"]:
        group = tuple((digest, size) for digest, size in rows)
        if (not 2 <= len(group) <= 4 or
                any(type(size) is not int or size <= 0 for _, size in group)):
            raise ValueError("Invalid unified LLVM unit block layout")
        total = sum(size for _, size in group)
        if total > BLOCK_LIMIT or archive.getinfo(block_name(group)).file_size != total:
            raise ValueError("Invalid unified LLVM unit block size")
        for digest, size in group:
            if not _is_digest(digest) or digest in locations:
                raise ValueError("Invalid unified LLVM unit block digest")
            locations[digest] = (group, size)
    return locations


def record_spans(archive):
    """Physical boundaries of compressed units, contracts, signatures and routes."""
    end = archive.start_dir
    records = {}
    for item in sorted(archive.infolist(), key=lambda i: i.header_offset, reverse=True):
        if item.filename in records or not 0 <= item.header_offset < end:
            raise ValueError("Invalid native record directory")
        records[item.filename] = (item, end - item.header_offset)
        end = item.header_offset
    if end:
        raise ValueError("Unexpected native archive prefix")
    return records


class NativeIndex:
    """Resolve each typed import once for both directions of lookup."""

    def __init__(self, archive, read):
        from ._entry_catalog import load_catalog

        index = read("unified_llvm.json")
        self.entries = index["entries"]
        typed = index.get("version") == 5
        if typed and (not isinstance(self.entries, dict) or not all(map(_is_digest, self.entries.values()))):
            raise ValueError("Invalid typed root digest")
        self.catalog = load_catalog(index, archive.read)
        self.imports = read_imports(archive, self.entries)
        routes = read("value_routes.json")
        replacements = read("value_implementations.json")
        if typed and (not routes or "value_implementations.json" not in archive.NameToInfo):
            raise ValueError("Missing typed call table")
        for helper, variants in replacements.items():
            if (not isinstance(variants, dict) or not isinstance(routes.get(helper), dict)
                    or not variants.keys() <= routes[helper].keys()
                    or not all(_is_digest(key) if typed else isinstance(key, str) for key in variants.values())):
                raise ValueError("Invalid typed implementation link")
        self.units, self.records, self.contracts = unit_records(archive, index, replacements)
        self.calls = {}
        self.callers = {}
        for helper, signatures in routes.items():
            if not isinstance(signatures, dict) or not signatures:
                raise ValueError("Invalid typed signatures")
            callers = self.callers[helper] = set()
            for signature, slots in signatures.items():
                if not isinstance(slots, dict) or not slots:
                    raise ValueError("Invalid typed slots")
                for original, users in slots.items():
                    if typed and not _is_digest(original):
                        raise ValueError("Invalid typed slot digest")
                    if not isinstance(users, list) or not users:
                        raise ValueError("Invalid typed callers")
                    selected = replacements.get(helper, {}).get(signature, original)
                    if typed and self.location(selected) not in self.records:
                        raise ValueError("Missing typed implementation record")
                    call = dict(helper=helper, signature=signature, original=original, selected=selected)
                    for symbol in users:
                        if not isinstance(symbol, str) or symbol not in self.entries:
                            raise ValueError("Unknown typed caller")
                        calls = self.calls.setdefault(symbol, {})
                        if original in calls:
                            raise ValueError("Conflicting typed call slot")
                        calls[original] = call
                        callers.add(symbol)
        for symbol, slots in self.calls.items():
            imports = self.imports.get(self.entries[symbol])
            if imports is not None and not slots.keys() <= set(imports):
                raise ValueError("Unrelated typed import")

    def location(self, unit):
        return self.units.get(unit, "code_units/" + unit + ".bc")

    def implementation(self, symbol):
        # The stored row is shared across callers. Only its scalar fields escape.
        return dict(unit=self.entries[symbol], calls=[row.copy() for row in self.calls.get(symbol, {}).values()])


class DeviceIndex(NativeIndex):
    """Resolve physical aliases without inventing portable typed call routes."""

    def __init__(self, archive, read, symbols):
        import json

        from ._entry_catalog import CATALOG, device_catalog

        self.calls, self.callers, self.imports = {}, {}, {}
        self.catalog = device_catalog(archive.NameToInfo, archive.read) if CATALOG in archive.NameToInfo else None
        symbols = self.catalog.primary if self.catalog is not None else symbols()
        names = archive.NameToInfo
        self.records = {name: (info.header_offset, length)
                        for name, (info, length) in record_spans(archive).items()}
        self.units = {}
        if "aot_metadata.json" in names:
            metadata = read("aot_metadata.json")
            aliases = {row["key"]: row["value"] for row in metadata["kernel_aliases"]}
            self.entries = {symbol: aliases.get(symbol, symbol) for symbol in symbols}
            fmt = metadata["kernel_format"]
            ext = "bc" if fmt == "bc-library" else fmt
            self.units = {unit: unit + "." + ext for unit in self.entries.values()}
            if DEVICE_BLOCKS in names:
                groups = json.loads(archive.read(DEVICE_BLOCKS))
                packed = index_blocks(archive, {"unit_blocks": [[(key, size) for key, size, _ in group]
                                                               for group in groups]})
                seen = set()
                for group in groups:
                    for key, _, suffix in group:
                        if not _is_digest(suffix):
                            raise ValueError("Invalid device unit symbol")
                        unit = "definition_" + suffix
                        if (unit not in self.units or unit in seen
                                or self.units[unit] in names or ext != "bc"):
                            raise ValueError("Invalid device unit block member")
                        seen.add(unit)
                        self.units[unit] = block_name(packed[key][0])
            # The native symbol inventory can include private accessors.
            roots = {unit: unit for unit in self.entries.values()}
            roots.update((name[:-3], name[:-3]) for name in names if "/" not in name and name.endswith(".bc"))
            self.imports = read_imports(archive, roots)
            if not self.imports and not any(name.startswith("code_units/") for name in names):
                self.imports = dict.fromkeys(self.entries.values(), ())
        else:
            self._shaders(read("metadata.json"), symbols)
        index = dict(entries=self.entries, members=names)
        imports = read_entry_imports(archive, index)
        has_contracts = bool(_contracts(names))
        self.contracts = {symbol: tuple(sorted(imports.get(name, ())))
                          for symbol, name in zip(sorted(symbols), _entry_names(symbols))
                          if name in imports or not has_contracts}

    def _shaders(self, metadata, symbols):
        # Mirror GFX shader_source: per-task override, then alias, then
        # the task itself. Shared functions may have a separate base and
        # either an external or an in-root relocation.
        def table(rows):
            return {row["key"]: row["value"] for row in rows}

        def locate(name):
            return name + ".b4" if name + ".b4" in self.records else name

        kernels = metadata["kernels"]
        aliases = {row["name"]: kernels[row["kernel_index"]]["name"]
                   for row in metadata.get("kernel_aliases", ())}
        self.entries = {symbol: aliases.get(symbol, symbol) for symbol in symbols}
        self.units = dict.fromkeys(self.entries.values(), "metadata.json")
        functions = {}
        links = metadata.get("shader_functions", ())
        for i, row in enumerate(links):
            refs = row["value"]
            if not isinstance(refs, list):
                if (metadata.get("metadata_version") != 25 or type(refs) is not int or not 0 <= refs < i
                        or not isinstance(links[refs]["value"], list) or not links[refs]["value"]):
                    raise ValueError("Invalid GFX shader link reference")
                refs = links[refs]["value"]
            if row["key"] in functions:
                raise ValueError("Duplicate GFX shader link")
            functions[row["key"]] = refs
        overrides = table(metadata.get("task_shader_sources", ()))
        sources = table(metadata.get("shader_aliases", ()))
        for index, kernel in enumerate(kernels):
            tasks = table(overrides.get(index, ()))
            files = set()
            for i, task in enumerate(kernel["tasks_attribs"]):
                name = task["name"]
                source = tasks.get(i, sources.get(name, name))
                refs = functions.get(source, ())
                files.add(locate(source + (".spvroot" if refs else ".spv")))
                for ref in refs:
                    if ref.get("base_sha256"):
                        files.add(locate("data/" + ref["base_sha256"] + ".bin"))
                    if not ref.get("relocation_in_root"):
                        files.add(locate("data/" + ref["sha256"] + ".bin"))
            self.imports[kernel["name"]] = tuple(sorted(files))
            self.units.update((name, name) for name in files)


def unit_records(archive, index, replacements):
    """Locate each unit as the native loader does, including packed root lanes."""
    spans = record_spans(archive)
    records = {name: (info.header_offset, length) for name, (info, length) in spans.items()
               if name.startswith(("code_units/", "unit_blocks/", "value_functions/", "records/"))}
    packed = index_blocks(archive, index) if "unit_blocks" in index else {}
    units = {key: block_name(group) for key, (group, _) in packed.items()}
    for variants in replacements.values():
        for key in variants.values():
            units[key] = "value_functions/" + key + ".bc"
    members = index.get("members", {})
    imports = read_entry_imports(archive, index)
    contracts = {}
    if imports:
        for symbol, name in zip(sorted(index["entries"]), _entry_names(index["entries"])):
            if name in imports:
                contracts[symbol] = tuple(sorted({members[key] for key in imports[name]}))
    return units, records, contracts


def pack_imports(roots, imports):
    """Each native root owns a set of imported units, even across entry aliases."""
    ordered = sorted(set(roots.values()))
    keys = sorted({key for root in ordered for key in imports.get(root, ())})
    ids = {key: n for n, key in enumerate(keys)}
    # Missing capture evidence must be distinguishable from a known leaf.
    return dict(units=keys, roots=[sorted({ids[key] for key in imports[root]}) if root in imports else None
                                  for root in ordered])


def read_imports(archive, roots):
    import json

    if "unit_imports.json" not in archive.NameToInfo:
        return {}
    table = json.loads(archive.read("unit_imports.json"))
    ordered = sorted(set(roots.values()))
    if not isinstance(table, dict) or set(table) != {"units", "roots"}:
        raise ValueError("Invalid native import table")
    units, rows = table["units"], table["roots"]
    if (not isinstance(rows, list) or len(rows) != len(ordered) or not isinstance(units, list)
            or not all(map(_is_digest, units)) or units != sorted(set(units))):
        raise ValueError("Invalid native import inventory")
    result = {}
    for unit, row in zip(ordered, rows):
        if row is None:
            continue
        if (not isinstance(row, list) or any(type(i) is not int or not 0 <= i < len(units) for i in row)
                or row != sorted(set(row))):
            raise ValueError("Invalid native import references")
        result[unit] = tuple(units[i] for i in row)
    return result


def _entry_names(roots):
    from urllib.parse import quote
    from ._entry_blocks import ENTRY_PREFIX

    for symbol in sorted(roots):
        yield ENTRY_PREFIX + quote(symbol, safe="-_.") + ".json"


def _contracts(members):
    return sorted(name for name in members if name.startswith("component_contracts/"))


def pack_entry_imports(roots, members, imports):
    """Project exact contract edges onto existing symbol and member tables."""
    ids = {name: i for i, name in enumerate(_contracts(members))}
    return [sorted({ids[key] for key in imports[name]}) if name in imports else None
            for name in _entry_names(roots)]


def read_entry_imports(archive, index):
    """A missing row requires reading the entry. An empty row proves no edges."""
    import json

    if "entry_imports.json" not in archive.NameToInfo:
        return {}
    rows = json.loads(archive.read("entry_imports.json"))
    roots = index["entries"]
    if not isinstance(rows, list) or len(rows) != len(roots):
        raise ValueError("Invalid entry import inventory")
    keys = _contracts(index["members"])
    imports = {}
    for name, row in zip(_entry_names(roots), rows):
        if row is None:
            continue
        if (not isinstance(row, list) or any(type(i) is not int or not 0 <= i < len(keys) for i in row)
                or row != sorted(set(row))):
            raise ValueError("Invalid entry import references")
        imports[name] = {keys[i] for i in row}
    return imports
