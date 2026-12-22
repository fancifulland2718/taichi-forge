"""Physical records of a unified native archive, shared by the linker and delivery."""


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
