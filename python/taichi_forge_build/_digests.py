"""Content digests for trusted local producer inputs. No frontend import."""
import hashlib
import os
import stat
import time


def _hash(stream, copy_to=None):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
        if copy_to is not None:
            copy_to.write(block)
    return digest.hexdigest()


def file_digest(path):
    with open(path, "rb") as stream:
        return _hash(stream)


if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes
    from functools import lru_cache

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _basic_info = _kernel.GetFileInformationByHandleEx
    _basic_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _volume_info = _kernel.GetVolumeInformationW
    _volume_info.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD,
                             wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPDWORD,
                             wintypes.LPWSTR, wintypes.DWORD)
    _drive_type = _kernel.GetDriveTypeW
    _drive_type.argtypes = (wintypes.LPCWSTR,)

    _create = _kernel.CreateFileW
    _create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _create.restype = wintypes.HANDLE

    def _open_input(path):
        handle = _create(path, 0x80000000, 1 | 4, None, 3, 0, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except OSError:
            ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(handle))
            raise
        return os.fdopen(fd, "rb")

    @lru_cache(maxsize=32)
    def _fixed_ntfs_volume(root):
        kind = ctypes.create_unicode_buffer(32)
        if (_drive_type(root) == 3 and
                _volume_info(root, None, 0, None, None, None, kind, len(kind)) and
                kind.value == "NTFS"):
            # Compare stat and fstat in the same identity domain. Windows'
            # GetVolumeInformationW serial is only 32 bits; st_dev can be 64.
            try:
                return os.stat(root).st_dev
            except OSError:
                return None
        return None

else:
    def _open_input(path):
        return open(path, "rb")


def _stamp(stream, path):
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_ino:
        return None
    change = info.st_ctime_ns
    if os.name == "nt":
        if _fixed_ntfs_volume(os.path.splitdrive(path)[0] + "\\") != info.st_dev:
            return None
        # FILE_BASIC_INFO: creation, access, write, metadata change (100 ns since 1601), flags.
        # On Windows Python 3.10 st_ctime is creation time, even for in-place writes.
        basic = (ctypes.c_int64 * 5)()
        if not _basic_info(msvcrt.get_osfhandle(stream.fileno()), 0, basic, ctypes.sizeof(basic)) or basic[3] <= 0:
            return None
        change = (basic[3] - 116444736000000000) * 100
    if max(change, info.st_mtime_ns) >= time.time_ns() - 2_000_000_000:
        return None  # A second same-size write can be in the same filesystem clock tick.
    return [2, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, change]


def checked_file_digest(path, previous, current):
    """Memoize stable local toolchain files. Hash recent or ambiguous files directly."""
    path = os.path.abspath(path)
    row = previous.get(path) if isinstance(previous, dict) else None
    with _open_input(path) as stream:
        stamp = _stamp(stream, path)
        if stamp and isinstance(row, dict) and row.get("stamp") == stamp:
            digest = row.get("sha256")
            if isinstance(digest, str) and len(digest) == 64:
                current[path] = row
                return digest
        digest = _hash(stream)
        if stamp and _stamp(stream, path) == stamp:
            current[path] = {"stamp": stamp, "sha256": digest}
        else:
            current.pop(path, None)
        return digest


def unchanged_file_digest(path, previous, current):
    try:
        return checked_file_digest(path, previous, current)
    except PermissionError as error:
        if getattr(error, "winerror", None) not in (32, 33):
            raise
        # The ordinary producer can still read a shared file; do not memoize it.
        current.pop(os.path.abspath(path), None)
        return file_digest(path)
