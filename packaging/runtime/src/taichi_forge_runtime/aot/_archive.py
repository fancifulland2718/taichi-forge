"""Resource limits scoped to a single immutable library or archive operation."""
import contextlib
import os
import zipfile
import zlib


MAX_INPUT = 2 << 30
MAX_MEMBER = 512 << 20
MAX_COUNT = 262144
MAX_TOTAL = 4 << 30


class Budget:
    def __init__(self, remaining=MAX_TOTAL):
        self.remaining = remaining

    def reserve(self, size):
        if not 0 <= size <= min(MAX_MEMBER, self.remaining):
            raise ValueError("Archive expansion limit exceeded")
        self.remaining -= size

    def decompress(self, data):
        if len(data) > MAX_MEMBER:
            raise ValueError("Compressed section too large")
        limit = min(self.remaining, MAX_MEMBER, (1 << 20) + 2048 * len(data))
        self.reserve(limit)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(data, limit + 1)
        if len(raw) > limit or not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid or oversized compressed section")
        self.remaining += limit - len(raw)
        return raw


def read_bytes(path, limit=MAX_MEMBER):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > limit:
            raise ValueError("Archive input too large")
        data = stream.read(size + 1)
        if len(data) != size:
            raise ValueError("Archive input changed")
        return data


class Archive(zipfile.ZipFile):
    """Keep the stdlib directory and CRC checks, including for streamed reads."""

    def __init__(self, path, *, budget=None, defer_duplicates=False):
        self._defer_duplicates = defer_duplicates
        self.budget = budget if budget is not None else Budget()
        super().__init__(path)

    def _RealGetContents(self):
        self.fp.seek(0, os.SEEK_END)
        size = self.fp.tell()
        if size > MAX_INPUT:
            raise ValueError("Archive input too large")
        # Bound zipfile's central directory read before it creates ZipInfo objects.
        end = zipfile._EndRecData(self.fp)
        if not end:
            raise zipfile.BadZipFile("Missing archive directory")
        if end[zipfile._ECD_ENTRIES_TOTAL] > MAX_COUNT or end[zipfile._ECD_SIZE] > 64 << 20:
            raise ValueError("Archive directory too large")
        super()._RealGetContents()
        if (len(self.filelist) != end[zipfile._ECD_ENTRIES_TOTAL] or
                not self._defer_duplicates and len(self.NameToInfo) != len(self.filelist)):
            raise ValueError("Inconsistent or duplicate archive members")
        total = 0
        for info in self.filelist:
            total += info.file_size
            if (info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or info.compress_size > size or info.file_size > MAX_MEMBER
                    or info.file_size > (1 << 20) + 2048 * info.compress_size or total > MAX_TOTAL):
                raise ValueError("Archive member exceeds limits")

    @contextlib.contextmanager
    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
        self.budget.reserve(info.file_size)
        with super().open(info, mode, pwd) as stream:
            # ZipExtFile normally truncates to the declared length. Allow one
            # sentinel byte so excess output cannot pass even with a matching CRC.
            stream._left += 1
            yield _CheckedReader(stream, info.file_size)


class _CheckedReader:
    def __init__(self, stream, size):
        self.stream, self.remaining = stream, size

    def read(self, size=-1):
        stream = self.stream
        data = stream.read(min(size, self.remaining + 1) if size >= 0 else self.remaining + 1)
        self.remaining -= len(data)
        if self.remaining < 0:
            raise ValueError("Archive member longer than declared")
        if not self.remaining:
            if (stream.read(1) or stream._compress_left or
                    stream._decompressor and not stream._decompressor.eof):
                raise ValueError("Incomplete or oversized archive member")
        elif size < 0 or (not data and size):
            raise ValueError("Truncated archive member")
        return data
