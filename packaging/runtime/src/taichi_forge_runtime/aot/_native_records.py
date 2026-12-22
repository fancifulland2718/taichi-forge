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
               if name.startswith(("code_units/", "unit_blocks/", "value_functions/"))}
    packed = index_blocks(archive, index) if "unit_blocks" in index else {}
    units = {key: block_name(group) for key, (group, _) in packed.items()}
    for variants in replacements.values():
        for key in variants.values():
            units[key] = "value_functions/" + key + ".bc"
    return units, records
