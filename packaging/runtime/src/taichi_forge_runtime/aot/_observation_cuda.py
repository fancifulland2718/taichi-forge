"""Optional CUDA host-visible slots for the ordinary observation queue.

Use the runtime's existing raw memory import. Never select a device or
associate a graphics context here. The runtime retains its primary context
for the process lifetime. All driver calls are outside the replay path.
"""

from contextlib import contextmanager
import ctypes as C
import os

from ._cuda_context import cuda_context_info


def _check(status, operation):
    if status:
        raise RuntimeError(f"CUDA observation {operation} failed with status {status}")


class _Driver:
    def __init__(self, api):
        self.library = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
        ptr, integer = C.c_void_p, C.c_int

        def bind(name, *args):
            function = getattr(self.library, name)
            function.argtypes, function.restype = args, integer
            return function

        self.uuid = bind("cuDeviceGetUuid", ptr, integer)
        self.attribute = bind("cuDeviceGetAttribute", C.POINTER(integer), integer, integer)
        self.retain = bind("cuDevicePrimaryCtxRetain", C.POINTER(ptr), integer)
        self.release = bind("cuDevicePrimaryCtxRelease_v2", integer)
        self.push = bind("cuCtxPushCurrent_v2", ptr)
        self.pop = bind("cuCtxPopCurrent_v2", C.POINTER(ptr))
        self.allocate = bind("cuMemHostAlloc", C.POINTER(ptr), C.c_size_t, C.c_uint)
        self.free = bind("cuMemFreeHost", ptr)
        self.import_memory = api.library["ti_import_cuda_memory"]
        self.import_memory.argtypes, self.import_memory.restype = (ptr, ptr, C.c_size_t), ptr

    @contextmanager
    def activate(self):
        context = C.c_void_p()
        _check(self.retain(C.byref(context), 0), "retain")
        try:
            _check(self.push(context), "activate")
            try:
                yield
            finally:
                _check(self.pop(C.byref(context)), "restore")
        finally:
            _check(self.release(0), "release")

    def attach(self, runtime, size):
        from ._runtime import _Memory

        host = C.c_void_p()
        with self.activate():
            # Non-write-combined host allocations have the same device
            # address under unified addressing, as for sparse diagnostics.
            status = self.allocate(C.byref(host), size, 0)
            if status in (2, 801):  # Pin budget exhausted or unsupported.
                return None
            _check(status, "pin")
            if not host:
                raise RuntimeError("CUDA observation allocation returned no address")
            try:
                C.memset(host, 0, size)
                handle = runtime._api.call(self.import_memory, runtime._handle, host, size)
                if not handle:
                    raise RuntimeError("CUDA observation import returned no handle")
            except BaseException:
                _check(self.free(host), "unpin")
                raise
            # Retire the raw import before the pin, including runtime-first
            # shutdown. A failed native retirement must leave the pin alive.
            try:
                memory = _Memory._from_import(runtime, handle, size)
                runtime._observation_pins[handle] = (self, host)
            except BaseException:
                runtime._api.call(runtime._api.ti_free_memory, runtime._handle, handle)
                runtime._resources.discard(("memory", handle))
                _check(self.free(host), "unpin")
                raise
            memory._snapshot_pointer = host
            return memory

    def unpin(self, pointer):
        with self.activate():
            _check(self.free(pointer), "unpin")


def observation_driver(runtime):
    try:
        facts = cuda_context_info(library_path=runtime._api.library._name)
        if (facts["context_mode"] != "ordinary" or facts["context_lifetime"] != "process"
                or not int(facts["device_uuid"], 16)):
            return None
        driver = _Driver(runtime._api)
    except (AttributeError, OSError, NotImplementedError):
        return None
    # Only qualify the existing ordinary device. CiG fallback can select
    # a different ordinal. Leave it on ordered transfers.
    uuid = (C.c_ubyte * 16)()
    _check(driver.uuid(uuid, 0), "device identity")
    if bytes(uuid).hex() != facts["device_uuid"]:
        return None
    supported = C.c_int()
    _check(driver.attribute(C.byref(supported), 41, 0), "unified addressing")
    return driver if supported.value else None
