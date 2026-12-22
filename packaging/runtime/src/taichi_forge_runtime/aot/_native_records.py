"""Physical records of a unified native archive, shared by the linker and delivery."""


BLOCK_LIMIT = 512 * 1024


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
            if (not isinstance(digest, str) or len(digest) != 64 or
                    any(c not in "0123456789abcdef" for c in digest) or digest in locations):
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
            or any(not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key)
                   for key in units) or units != sorted(set(units))):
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
